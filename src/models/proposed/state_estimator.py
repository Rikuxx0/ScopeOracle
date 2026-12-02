"""Nonabsorbing latent-state membership from a causal GRU hidden state."""

import torch
from torch import nn


class LatentStateEstimator(nn.Module):
    def __init__(self, hidden_dim: int = 256, num_latent_states: int = 4):
        super().__init__()
        if hidden_dim < 1 or num_latent_states < 1:
            raise ValueError("State estimator dimensions must be positive")
        self.hidden_dim = hidden_dim
        self.num_latent_states = num_latent_states
        self.linear = nn.Linear(hidden_dim, num_latent_states)

    def forward(self, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if hidden.ndim < 1 or hidden.shape[-1] != self.hidden_dim:
            raise ValueError("GRU hidden state has the wrong final dimension")
        if not torch.is_floating_point(hidden) or not torch.isfinite(hidden).all():
            raise ValueError("GRU hidden state must be finite floating point")
        membership = torch.softmax(self.linear(hidden), dim=-1)
        initial = torch.cat((membership, torch.zeros_like(membership[..., :1])), dim=-1)
        return membership, initial
