"""RMB-free raw GRU and RMB-preserving monotonic-hazard GRU."""

from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

from src.models.proposed.head import ScopeOracleForecastHead
from src.models.proposed.schema import ScopeOracleConfig
from src.models.traces.rmb.model import MechanismDiscovery
from src.models.traces.rmb.trainer import set_seed
from src.models.traces.sequence import delta_features, validate_sequence
from src.models.traces.stage_b.model import TracesCoreAuditor
from src.models.traces.stage_b.schema import StageBConfig


class RawGRUBackbone(nn.Module):
    """Same raw projection, delta construction, and GRU size as Stage-B."""

    def __init__(self, observer_dim: int, config: StageBConfig):
        super().__init__()
        if observer_dim < 1:
            raise ValueError("Observer dimension must be positive")
        self.observer_dim = observer_dim
        self.config = config
        self.base_dim = config.raw_dim
        self.input_dim = 2 * config.raw_dim
        self.raw_proj = nn.Sequential(
            nn.LayerNorm(observer_dim),
            nn.Linear(observer_dim, config.raw_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.raw_dim, config.raw_dim),
        )
        self.input_ln = nn.LayerNorm(self.input_dim)
        self.gru = nn.GRU(
            self.input_dim,
            config.hidden_size,
            num_layers=config.gru_layers,
            dropout=config.dropout if config.gru_layers > 1 else 0.0,
            batch_first=True,
            bidirectional=False,
        )

    def encode(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        hidden: torch.Tensor | None = None,
        previous_base: torch.Tensor | None = None,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
        lengths = validate_sequence(x, mask, self.observer_dim)
        if (hidden is None) != (previous_base is None):
            raise ValueError(
                "Incremental state and previous raw base must travel together"
            )
        if hidden is not None and hidden.shape != (
            self.config.gru_layers,
            x.shape[0],
            self.config.hidden_size,
        ):
            raise ValueError("Invalid raw GRU hidden shape")
        if previous_base is not None and previous_base.shape != (
            x.shape[0],
            self.base_dim,
        ):
            raise ValueError("Invalid previous raw feature shape")
        base = self.raw_proj(x)
        features = delta_features(base, mask)
        if previous_base is not None:
            features[:, 0, self.base_dim :] = base[:, 0] - previous_base
        features = self.input_ln(features)
        packed = nn.utils.rnn.pack_padded_sequence(
            features, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        packed_out, next_hidden = self.gru(packed, hidden)
        states, _ = nn.utils.rnn.pad_packed_sequence(
            packed_out, batch_first=True, total_length=x.shape[1]
        )
        last_base = base[torch.arange(x.shape[0], device=x.device), lengths - 1]
        return {"g": states, "features": features}, next_hidden, last_base


class HiddenStatesGRU(RawGRUBackbone):
    def __init__(self, observer_dim: int, config: StageBConfig):
        super().__init__(observer_dim, config)
        self.horizon_heads = nn.ModuleList(
            nn.Linear(config.hidden_size, 1) for _ in config.horizons
        )

    def logits_from_states(self, states: torch.Tensor) -> torch.Tensor:
        return torch.cat([head(states) for head in self.horizon_heads], dim=-1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> dict[str, torch.Tensor]:
        encoded, _, _ = self.encode(x, mask)
        logits = self.logits_from_states(encoded["g"])
        return {**encoded, "horizon_logits": logits, "horizon_scores": logits.sigmoid()}

    def step(self, x, hidden=None, previous_base=None):
        mask = torch.ones((x.shape[0], 1), dtype=torch.bool, device=x.device)
        encoded, next_hidden, last_base = self.encode(
            x.unsqueeze(1), mask, hidden, previous_base
        )
        return (
            self.logits_from_states(encoded["g"])[:, 0].sigmoid(),
            next_hidden,
            last_base,
        )


class ScopeOracleWithoutRMB(RawGRUBackbone):
    def __init__(
        self, observer_dim: int, config: StageBConfig, proposed: ScopeOracleConfig
    ):
        if (
            proposed.hidden_dim != config.hidden_size
            or proposed.horizons != config.horizons
        ):
            raise ValueError("Raw backbone and ScopeOracle Head settings differ")
        super().__init__(observer_dim, config)
        self.proposed_config = proposed
        self.forecast_head = ScopeOracleForecastHead(proposed)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> dict[str, torch.Tensor]:
        encoded, _, _ = self.encode(x, mask)
        forecast = self.forecast_head(encoded["g"])
        return {
            **encoded,
            **forecast,
            "horizon_scores": forecast["horizon_probabilities"],
        }

    def step(self, x, hidden=None, previous_base=None):
        mask = torch.ones((x.shape[0], 1), dtype=torch.bool, device=x.device)
        encoded, next_hidden, last_base = self.encode(
            x.unsqueeze(1), mask, hidden, previous_base
        )
        scores = self.forecast_head(encoded["g"])["horizon_probabilities"][:, 0]
        return scores, next_hidden, last_base


def hazard_probabilities(
    hazard_logits: torch.Tensor,
    horizons: tuple[int, ...] = (1, 3, 5),
) -> torch.Tensor:
    if hazard_logits.ndim < 1 or hazard_logits.shape[-1] < max(horizons):
        raise ValueError("Hazard logits do not cover requested horizons")
    log_survival = F.logsigmoid(-hazard_logits).cumsum(dim=-1)
    values = []
    for horizon in horizons:
        values.append(
            torch.zeros_like(log_survival[..., :1])
            if horizon == 0
            else -torch.expm1(log_survival[..., horizon - 1 : horizon])
        )
    return torch.cat(values, dim=-1)


class MonotonicGRU(TracesCoreAuditor):
    def __init__(self, rmb: MechanismDiscovery, config: StageBConfig):
        if config.horizons != (1, 3, 5):
            raise ValueError("Monotonic GRU currently requires Horizons 1, 3, 5")
        super().__init__(rmb, config)
        self.hazard_head = nn.Linear(config.hidden_size, 5)
        for head in (self.local_evidence_head, self.state_risk_head):
            for parameter in head.parameters():
                parameter.requires_grad_(False)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> dict[str, torch.Tensor]:
        encoded, _, _ = self.encode(x, mask)
        hazards = self.hazard_head(encoded["g"])
        scores = hazard_probabilities(hazards, self.config.horizons)
        return {**encoded, "hazard_logits": hazards, "horizon_scores": scores}

    def step(self, x, hidden=None, previous_base=None):
        mask = torch.ones((x.shape[0], 1), dtype=torch.bool, device=x.device)
        encoded, next_hidden, last_base = self.encode(
            x.unsqueeze(1), mask, hidden, previous_base
        )
        scores = hazard_probabilities(
            self.hazard_head(encoded["g"]), self.config.horizons
        )[:, 0]
        return scores, next_hidden, last_base


def initialize_raw_pair(
    observer_dim: int, stage: StageBConfig, proposed: ScopeOracleConfig, *, seed: int
):
    set_seed(seed)
    direct = HiddenStatesGRU(observer_dim, deepcopy(stage))
    set_seed(seed)
    markov = ScopeOracleWithoutRMB(observer_dim, deepcopy(stage), deepcopy(proposed))
    for name in ("raw_proj", "input_ln", "gru"):
        for key, value in getattr(direct, name).state_dict().items():
            if not torch.equal(value, getattr(markov, name).state_dict()[key]):
                raise RuntimeError("Raw backbone initializations differ")
    return direct, markov
