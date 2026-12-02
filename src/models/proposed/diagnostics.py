"""Latent-state utilization, transition, and temporal diagnostics."""

import torch

from .absorption import absorption_probabilities, validate_chain


def gradient_norms(model: torch.nn.Module) -> dict[str, float]:
    result = {}
    for name, parameter in model.named_parameters():
        if parameter.grad is not None:
            result[name] = float(parameter.grad.detach().norm().cpu())
    return result


@torch.no_grad()
def latent_diagnostics(
    membership: torch.Tensor,
    transition: torch.Tensor,
    horizons: tuple[int, ...] = (1, 3, 5),
) -> dict:
    if membership.ndim < 2:
        raise ValueError("Expected batched latent memberships")
    k = membership.shape[-1]
    initial = torch.cat((membership, torch.zeros_like(membership[..., :1])), -1)
    validate_chain(initial, transition)
    flattened = membership.reshape(-1, k)
    mean = flattened.mean(0)
    variance = flattened.var(0, unbiased=False)
    top_counts = torch.bincount(flattened.argmax(-1), minlength=k)
    entropy = -(flattened * flattened.clamp_min(1e-30).log()).sum(-1)
    rows = transition[:-1]
    row_norms = rows.norm(dim=-1)
    similarities = rows @ rows.T / (row_norms[:, None] * row_norms[None, :])
    basis = torch.eye(k, device=transition.device, dtype=transition.dtype)
    basis_initial = torch.cat(
        (basis, torch.zeros((k, 1), device=basis.device, dtype=basis.dtype)), -1
    )
    per_state = absorption_probabilities(basis_initial, transition, horizons)
    nonfinite = int(
        (~torch.isfinite(membership)).sum() + (~torch.isfinite(transition)).sum()
    )
    return {
        "membership_mean": mean.cpu().tolist(),
        "membership_variance": variance.cpu().tolist(),
        "top_state_counts": top_counts.cpu().tolist(),
        "mean_entropy": float(entropy.mean().cpu()),
        "effective_state_count": float(torch.exp(entropy.mean()).cpu()),
        "unused_top_states": int((top_counts == 0).sum()),
        "row_cosine_similarity": similarities.cpu().tolist(),
        "per_state_horizon_absorption": per_state.cpu().tolist(),
        "direct_absorption": transition[:-1, -1].cpu().tolist(),
        "nonfinite_values": nonfinite,
    }


def predicted_next_given_survival(
    membership: torch.Tensor, transition: torch.Tensor
) -> torch.Tensor:
    initial = torch.cat((membership, torch.zeros_like(membership[..., :1])), -1)
    validate_chain(initial, transition)
    numerator = membership @ transition[:-1, :-1]
    survival = numerator.sum(-1, keepdim=True)
    if (survival <= 0).any():
        raise ValueError(
            "Next-state distribution is undefined after certain absorption"
        )
    return numerator / survival


@torch.no_grad()
def temporal_consistency(
    membership: torch.Tensor,
    next_membership: torch.Tensor,
    transition: torch.Tensor,
) -> dict[str, float]:
    if (
        membership.shape != next_membership.shape
        or not torch.isfinite(next_membership).all()
    ):
        raise ValueError("Next observed membership shape or values are invalid")
    predicted = predicted_next_given_survival(membership, transition)
    initial = torch.cat(
        (next_membership, torch.zeros_like(next_membership[..., :1])), -1
    )
    validate_chain(initial, transition)
    l1 = (predicted - next_membership).abs().sum(-1)
    midpoint = (predicted + next_membership) / 2
    tiny = 1e-30
    kl_a = (
        predicted * (predicted.clamp_min(tiny).log() - midpoint.clamp_min(tiny).log())
    ).sum(-1)
    kl_b = (
        next_membership
        * (next_membership.clamp_min(tiny).log() - midpoint.clamp_min(tiny).log())
    ).sum(-1)
    js = (kl_a + kl_b) / 2
    return {"mean_l1": float(l1.mean().cpu()), "mean_js": float(js.mean().cpu())}
