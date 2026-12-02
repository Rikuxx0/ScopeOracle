"""Differentiable finite-horizon authorization absorption probabilities."""

from collections.abc import Sequence

import torch


def validate_chain(initial: torch.Tensor, transition: torch.Tensor) -> None:
    if (
        not torch.is_floating_point(initial)
        or not torch.is_floating_point(transition)
        or initial.dtype not in (torch.float32, torch.float64)
        or initial.ndim < 1
        or transition.ndim != 2
        or transition.shape[0] != transition.shape[1]
        or transition.shape[0] != initial.shape[-1]
        or transition.shape[0] < 2
    ):
        raise ValueError("Initial distribution and transition matrix shapes differ")
    if initial.device != transition.device or initial.dtype != transition.dtype:
        raise ValueError("Initial distribution and transition must share dtype/device")
    if not torch.isfinite(initial).all() or not torch.isfinite(transition).all():
        raise ValueError("Nonfinite Markov state or transition")
    tolerance = 1e-5 if initial.dtype == torch.float32 else 1e-10
    if (
        (initial < 0).any()
        or (transition < 0).any()
        or (initial > 1 + tolerance).any()
        or (transition > 1 + tolerance).any()
        or not torch.allclose(
            initial.sum(-1), torch.ones_like(initial[..., 0]), atol=tolerance, rtol=0
        )
        or not torch.allclose(
            transition.sum(-1),
            torch.ones_like(transition[:, 0]),
            atol=tolerance,
            rtol=0,
        )
        or not torch.equal(initial[..., -1], torch.zeros_like(initial[..., -1]))
        or not torch.equal(
            transition[-1],
            torch.nn.functional.one_hot(
                torch.tensor(transition.shape[0] - 1, device=transition.device),
                transition.shape[0],
            ).to(transition.dtype),
        )
    ):
        raise ValueError("Invalid probability simplex or absorbing row")


def absorption_probabilities(
    initial: torch.Tensor,
    transition: torch.Tensor,
    horizons: Sequence[int] = (1, 3, 5),
) -> torch.Tensor:
    """Compute all horizons in one causal propagation without detach/NumPy."""
    validate_chain(initial, transition)
    requested = tuple(horizons)
    if not requested or any(type(h) is not int or h < 0 for h in requested):
        raise ValueError("Horizons must be nonnegative integers")
    values = {0: initial[..., -1]}
    state = initial
    for step in range(1, max(requested) + 1):
        state = state @ transition
        if step in requested:
            values[step] = state[..., -1]
    # Clamp only possible roundoff outside [0,1], never sort horizons.
    return torch.stack([values[h].clamp(0, 1) for h in requested], dim=-1)


def absorption_by_matrix_power(
    initial: torch.Tensor, transition: torch.Tensor, horizon: int
) -> torch.Tensor:
    validate_chain(initial, transition)
    if type(horizon) is not int or horizon < 0:
        raise ValueError("Horizon must be a nonnegative integer")
    return (initial @ torch.linalg.matrix_power(transition, horizon))[..., -1]


def absorption_by_transient_matrix(
    membership: torch.Tensor, transition: torch.Tensor, horizon: int
) -> torch.Tensor:
    """Independent reference formula; cancellation is possible when q is tiny."""
    if type(horizon) is not int or horizon < 0:
        raise ValueError("Horizon must be a nonnegative integer")
    if membership.shape[-1] != transition.shape[0] - 1:
        raise ValueError("Membership and transient matrix dimensions differ")
    initial = torch.cat((membership, torch.zeros_like(membership[..., :1])), -1)
    validate_chain(initial, transition)
    q = transition[:-1, :-1]
    survival = membership @ torch.linalg.matrix_power(q, horizon)
    return 1 - survival.sum(-1)
