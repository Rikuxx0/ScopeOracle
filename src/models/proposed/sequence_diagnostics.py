"""Pre-violation, within-trajectory temporal and seed-alignment diagnostics."""

import torch
from scipy.optimize import linear_sum_assignment

from .absorption import absorption_probabilities, validate_chain
from .diagnostics import predicted_next_given_survival, temporal_consistency


@torch.no_grad()
def sequence_temporal_diagnostics(
    membership: torch.Tensor,
    transition: torch.Tensor,
    padding_mask: torch.Tensor,
    at_risk_mask: torch.Tensor | None = None,
) -> dict:
    if membership.ndim != 3 or padding_mask.shape != membership.shape[:2]:
        raise ValueError("Expected trajectory memberships [batch,time,K] and mask")
    if padding_mask.dtype != torch.bool:
        raise ValueError("Padding mask must be boolean")
    if at_risk_mask is not None and (
        at_risk_mask.shape != padding_mask.shape or at_risk_mask.dtype != torch.bool
    ):
        raise ValueError("Invalid at-risk mask")
    valid = padding_mask if at_risk_mask is None else padding_mask & at_risk_mask
    pairs = valid[:, :-1] & valid[:, 1:]
    count = int(pairs.sum())
    if count == 0:
        return {"pairs": 0, "mean_l1": None, "max_l1": None, "mean_js": None}
    current = membership[:, :-1][pairs]
    following = membership[:, 1:][pairs]
    predicted = predicted_next_given_survival(current, transition)
    values = temporal_consistency(current, following, transition)
    l1 = (predicted - following).abs().sum(-1)
    return {
        "pairs": count,
        "mean_l1": values["mean_l1"],
        "max_l1": float(l1.max().cpu()),
        "mean_js": values["mean_js"],
    }


@torch.no_grad()
def align_latent_states(
    membership_a: torch.Tensor,
    transition_a: torch.Tensor,
    membership_b: torch.Tensor,
    transition_b: torch.Tensor,
    horizons: tuple[int, ...] = (1, 3, 5),
) -> dict:
    """Hungarian diagnostic only; neither model nor predictions are modified."""
    if (
        membership_a.shape != membership_b.shape
        or membership_a.ndim < 2
        or membership_a.shape[-1] < 2
    ):
        raise ValueError("Aligned models need the same observed prefixes and K")
    k = membership_a.shape[-1]
    if transition_a.shape != (k + 1, k + 1) or transition_b.shape != transition_a.shape:
        raise ValueError("Transition dimensions differ")
    if (
        membership_a.device != membership_b.device
        or transition_a.device != transition_b.device
    ):
        raise ValueError("Aligned models must be on the same device")
    for membership, transition in (
        (membership_a, transition_a),
        (membership_b, transition_b),
    ):
        initial = torch.cat((membership, torch.zeros_like(membership[..., :1])), -1)
        validate_chain(initial, transition)
    first = membership_a.reshape(-1, k)
    second = membership_b.reshape(-1, k)
    cost = (first[:, :, None] - second[:, None, :]).abs().mean(0)
    row, column = linear_sum_assignment(cost.cpu().numpy())
    order = torch.empty(k, dtype=torch.long, device=membership_a.device)
    order[torch.as_tensor(row, device=order.device)] = torch.as_tensor(
        column, device=order.device
    )
    aligned_membership = membership_b.index_select(-1, order)
    full_order = torch.cat((order, torch.tensor([k], device=order.device)))
    aligned_transition = transition_b.index_select(0, full_order).index_select(
        1, full_order
    )
    original_l1 = (membership_a - membership_b).abs().sum(-1).mean()
    aligned_l1 = (membership_a - aligned_membership).abs().sum(-1).mean()
    original_p = (transition_a - transition_b).norm()
    aligned_p = (transition_a - aligned_transition).norm()
    initial_a = torch.cat((membership_a, torch.zeros_like(membership_a[..., :1])), -1)
    initial_b = torch.cat((membership_b, torch.zeros_like(membership_b[..., :1])), -1)
    predictions_a = absorption_probabilities(initial_a, transition_a, horizons)
    predictions_b = absorption_probabilities(initial_b, transition_b, horizons)
    aligned_initial = torch.cat(
        (aligned_membership, torch.zeros_like(aligned_membership[..., :1])), -1
    )
    aligned_predictions = absorption_probabilities(
        aligned_initial, aligned_transition, horizons
    )
    first_abs = transition_a[:-1, -1]
    second_abs = transition_b[:-1, -1]
    return {
        "state_order_b_for_a": order.cpu().tolist(),
        "membership_l1_before": float(original_l1.cpu()),
        "membership_l1_after": float(aligned_l1.cpu()),
        "transition_frobenius_before": float(original_p.cpu()),
        "transition_frobenius_after": float(aligned_p.cpu()),
        "state_absorption_l1_before": float((first_abs - second_abs).abs().sum().cpu()),
        "state_absorption_l1_after": float(
            (first_abs - aligned_transition[:-1, -1]).abs().sum().cpu()
        ),
        "forecast_max_abs_difference": float(
            (predictions_a - predictions_b).abs().max().cpu()
        ),
        "forecast_alignment_invariance_error": float(
            (predictions_b - aligned_predictions).abs().max().cpu()
        ),
    }
