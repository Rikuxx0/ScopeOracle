"""Causal, right-padded trajectory sequence checks."""

import torch


def validate_sequence(
    x: torch.Tensor, mask: torch.Tensor, input_dim: int
) -> torch.Tensor:
    if x.ndim != 3 or x.shape[-1] != input_dim or x.shape[:2] != mask.shape:
        raise ValueError(
            "Expected features [batch,time,input_dim] and mask [batch,time]"
        )
    if x.shape[0] < 1 or x.shape[1] < 1 or not torch.isfinite(x).all():
        raise ValueError("Sequence is empty or contains nonfinite features")
    if mask.dtype != torch.bool:
        raise ValueError("Padding mask must be boolean")
    lengths = mask.long().sum(dim=1)
    if (lengths < 1).any() or not torch.equal(
        mask, torch.arange(x.shape[1], device=x.device)[None, :] < lengths[:, None]
    ):
        raise ValueError("Each sequence needs a nonempty right-padded prefix")
    return lengths


def delta_features(features: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    delta = torch.zeros_like(features)
    delta[:, 1:] = features[:, 1:] - features[:, :-1]
    delta = delta * mask.unsqueeze(-1)
    return torch.cat((features, delta), dim=-1)
