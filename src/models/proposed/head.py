"""Exchangeable GRU-to-risk head for the ScopeOracle proposal."""

import torch
from torch import nn

from .absorption import absorption_probabilities
from .schema import ScopeOracleConfig
from .state_estimator import LatentStateEstimator
from .transition import AbsorbingTransition


class ScopeOracleForecastHead(nn.Module):
    def __init__(self, config: ScopeOracleConfig | None = None):
        super().__init__()
        self.config = config or ScopeOracleConfig()
        self.state_estimator = LatentStateEstimator(
            self.config.hidden_dim, self.config.num_latent_states
        )
        self.transition = AbsorbingTransition(
            self.config.num_latent_states,
            initialization=self.config.initialization,
            initial_absorption=self.config.initial_absorption,
            initial_self_loop=self.config.initial_self_loop,
            asymmetry_strength=self.config.asymmetry_strength,
            initialization_seed=self.config.initialization_seed,
        )

    def forward(
        self, hidden: torch.Tensor, horizons: tuple[int, ...] | None = None
    ) -> dict[str, torch.Tensor]:
        membership, initial = self.state_estimator(hidden)
        matrix = self.transition()
        forecast = absorption_probabilities(
            initial, matrix, horizons or self.config.horizons
        )
        return {
            "membership": membership,
            "initial_distribution": initial,
            "transition_matrix": matrix,
            "horizon_probabilities": forecast,
        }
