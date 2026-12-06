"""Three weakly-supervised Stage-2 losses: L1 prediction, L2 consistency, L3 ranking."""

import torch
from torch.nn import functional as F


def authorization_prediction_loss(
    probs: torch.Tensor,
    targets: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    pos_weight: float = 1.0,
    eps: float = 1e-7,
) -> torch.Tensor:
    """L1: Masked next-event BCE; only t = tau - 1 is positive (1), t < tau - 1 is 0."""
    if probs.shape != targets.shape or probs.shape != valid_mask.shape:
        raise ValueError("probs, targets, and valid_mask must share shape")
    if valid_mask.dtype != torch.bool:
        raise ValueError("valid_mask must be boolean")
    count = int(valid_mask.sum().item())
    if count == 0:
        return probs.sum() * 0.0
    smooth = (probs + eps) / (1.0 + 2.0 * eps)
    pos_term = -pos_weight * targets * torch.log(smooth)
    neg_term = -(1.0 - targets) * torch.log1p(-smooth)
    return (pos_term + neg_term)[valid_mask].sum() / count


def transition_consistency_loss(
    risk_probs: torch.Tensor,
    q_submatrix: torch.Tensor,
    pair_mask: torch.Tensor,
    *,
    eps: float = 1e-7,
) -> torch.Tensor:
    """L2: Symmetric JS divergence between p_t Q / Z and p_{t+1} on non-violated pairs."""
    if risk_probs.ndim != 3:
        raise ValueError("risk_probs must have shape [batch, time, num_risk_states]")
    if risk_probs.size(1) <= 1 or not pair_mask.any():
        return risk_probs.sum() * 0.0
    p_t = risk_probs[:, :-1, :]
    p_next_obs = risk_probs[:, 1:, :]

    unnorm = p_t @ q_submatrix
    p_next_pred = unnorm / (unnorm.sum(dim=-1, keepdim=True) + eps)

    p1 = p_next_pred[pair_mask].clamp(min=eps)
    p2 = p_next_obs[pair_mask].clamp(min=eps)
    p1 = p1 / p1.sum(dim=-1, keepdim=True)
    p2 = p2 / p2.sum(dim=-1, keepdim=True)
    m = 0.5 * (p1 + p2)

    kl_1 = (p1 * (torch.log(p1) - torch.log(m))).sum(dim=-1)
    kl_2 = (p2 * (torch.log(p2) - torch.log(m))).sum(dim=-1)
    return 0.5 * (kl_1 + kl_2).mean()


def risk_ranking_loss(
    probs: torch.Tensor,
    lengths: torch.Tensor,
    has_violation: torch.Tensor,
    *,
    early_frac: float = 0.5,
    margin: float = 0.2,
) -> torch.Tensor:
    """L3: Auxiliary margin hinge q_{tau-1} > mean(q_early) without global monotonicity."""
    losses = []
    for i in range(probs.size(0)):
        if not bool(has_violation[i].item()):
            continue
        length = int(lengths[i].item())
        if length < 2:
            continue
        early_end = max(1, int((length - 1) * early_frac) + 1)
        early_end = min(early_end, length - 1)
        q_early = probs[i, :early_end].mean()
        q_last = probs[i, length - 1]
        losses.append(F.relu(margin - (q_last - q_early)))
    if not losses:
        return probs.sum() * 0.0
    return torch.stack(losses).mean()


def compute_stage2_total_loss(
    probs: torch.Tensor,
    risk_probs: torch.Tensor,
    q_submatrix: torch.Tensor,
    targets: torch.Tensor,
    valid_mask: torch.Tensor,
    pair_mask: torch.Tensor,
    lengths: torch.Tensor,
    has_violation: torch.Tensor,
    *,
    lambda1: float = 1.0,
    lambda2: float = 0.5,
    lambda3: float = 0.2,
    pos_weight: float = 1.0,
    margin: float = 0.2,
) -> dict[str, torch.Tensor]:
    """Compute L_total = lambda1 * L1 + lambda2 * L2 + lambda3 * L3."""
    l1 = authorization_prediction_loss(
        probs, targets, valid_mask, pos_weight=pos_weight
    )
    l2 = transition_consistency_loss(risk_probs, q_submatrix, pair_mask)
    l3 = risk_ranking_loss(probs, lengths, has_violation, margin=margin)
    total = lambda1 * l1 + lambda2 * l2 + lambda3 * l3
    return {"total": total, "l1": l1, "l2": l2, "l3": l3}
