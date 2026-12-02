"""Frozen-RMB causal TRACES backbone with the ScopeOracle Markov head."""

from copy import deepcopy

import torch

from src.models.traces.rmb.model import MechanismDiscovery
from src.models.traces.rmb.trainer import set_seed
from src.models.traces.stage_b.model import TracesCoreAuditor, TracesScopeAuditor
from src.models.traces.stage_b.schema import StageBConfig

from .head import ScopeOracleForecastHead
from .schema import ScopeOracleConfig

BACKBONE_MODULES = ("raw_proj", "input_ln", "gru")


class ScopeOracleModel(TracesCoreAuditor):
    """Use Stage-B's exact causal encoder, without its direct forecast head."""

    def __init__(
        self,
        rmb: MechanismDiscovery,
        stage_b_config: StageBConfig,
        proposed_config: ScopeOracleConfig,
    ) -> None:
        if proposed_config.hidden_dim != stage_b_config.hidden_size:
            raise ValueError("ScopeOracle head and GRU hidden dimensions differ")
        if proposed_config.horizons != stage_b_config.horizons:
            raise ValueError("ScopeOracle and Stage-B horizons differ")
        super().__init__(rmb, stage_b_config)
        self.proposed_config = proposed_config
        self.forecast_head = ScopeOracleForecastHead(proposed_config)
        # These paper Core heads have no ScopeJudge supervision and are unused.
        for head in (self.local_evidence_head, self.state_risk_head):
            for parameter in head.parameters():
                parameter.requires_grad_(False)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> dict[str, torch.Tensor]:
        encoded, _, _ = self.encode(x, mask)
        forecast = self.forecast_head(encoded["g"])
        return {
            **encoded,
            **forecast,
            "horizon_scores": forecast["horizon_probabilities"],
        }

    def step(
        self,
        x: torch.Tensor,
        hidden: torch.Tensor | None = None,
        previous_base: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if x.ndim != 2:
            raise ValueError("Incremental input must be [batch,observer_dim]")
        mask = torch.ones((x.shape[0], 1), device=x.device, dtype=torch.bool)
        encoded, next_hidden, last_base = self.encode(
            x.unsqueeze(1), mask, hidden, previous_base
        )
        forecast = self.forecast_head(encoded["g"])
        return (
            forecast["horizon_probabilities"][:, 0],
            forecast["membership"][:, 0],
            next_hidden,
            last_base,
        )


def backbone_state(model: TracesCoreAuditor) -> dict[str, torch.Tensor]:
    return {
        f"{module}.{name}": value.detach().cpu().clone()
        for module in BACKBONE_MODULES
        for name, value in getattr(model, module).state_dict().items()
    }


def initialize_fair_pair(
    rmb: MechanismDiscovery,
    stage_b_config: StageBConfig,
    proposed_config: ScopeOracleConfig,
    *,
    seed: int,
) -> tuple[TracesScopeAuditor, ScopeOracleModel]:
    """Same fresh RMB and backbone initialization, never a trained GRU transfer."""
    if seed < 0:
        raise ValueError("Seed must be nonnegative")
    set_seed(seed)
    direct = TracesScopeAuditor(deepcopy(rmb), stage_b_config)
    set_seed(seed)
    proposed = ScopeOracleModel(deepcopy(rmb), stage_b_config, proposed_config)
    direct_state, proposed_state = backbone_state(direct), backbone_state(proposed)
    if any(
        not torch.equal(value, proposed_state[key])
        for key, value in direct_state.items()
    ):
        raise RuntimeError("Fresh direct and proposed backbone weights differ")
    return direct, proposed
