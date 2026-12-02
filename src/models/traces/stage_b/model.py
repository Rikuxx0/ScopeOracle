"""Official Stage-B feature path and causal ScopeJudge horizon heads."""

import torch
from torch import nn

from src.models.traces.rmb.model import MechanismDiscovery
from src.models.traces.sequence import delta_features, validate_sequence

from .schema import StageBConfig


def _head(hidden_size: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.LayerNorm(hidden_size),
        nn.Linear(hidden_size, hidden_size),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_size, 1),
    )


class TracesCoreAuditor(nn.Module):
    """Stage-B architecture; trajectory-level weak supervision is separate."""

    def __init__(self, rmb: MechanismDiscovery, config: StageBConfig):
        super().__init__()
        self.rmb = rmb
        self.config = config
        for parameter in self.rmb.parameters():
            parameter.requires_grad_(False)
        self.rmb.eval()
        self.raw_proj = nn.Sequential(
            nn.LayerNorm(rmb.config.input_dim),
            nn.Linear(rmb.config.input_dim, config.raw_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.raw_dim, config.raw_dim),
        )
        self.base_dim = config.raw_dim + rmb.config.z_dim + 2 * rmb.config.k_mech
        self.input_dim = 2 * self.base_dim
        self.input_ln = nn.LayerNorm(self.input_dim)
        self.gru = nn.GRU(
            self.input_dim,
            config.hidden_size,
            num_layers=config.gru_layers,
            dropout=config.dropout if config.gru_layers > 1 else 0.0,
            batch_first=True,
            bidirectional=False,
        )
        self.local_evidence_head = _head(config.hidden_size, config.dropout)
        self.state_risk_head = _head(config.hidden_size, config.dropout)

    def train(self, mode: bool = True):
        super().train(mode)
        self.rmb.eval()
        return self

    def encode(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        hidden: torch.Tensor | None = None,
        previous_base: torch.Tensor | None = None,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
        lengths = validate_sequence(x, mask, self.rmb.config.input_dim)
        if (hidden is None) != (previous_base is None):
            raise ValueError(
                "Incremental GRU hidden state and previous feature must travel together"
            )
        if hidden is not None and hidden.shape != (
            self.config.gru_layers,
            x.shape[0],
            self.config.hidden_size,
        ):
            raise ValueError("Invalid GRU hidden state shape")
        if previous_base is not None and previous_base.shape != (
            x.shape[0],
            self.base_dim,
        ):
            raise ValueError("Invalid previous feature shape")
        with torch.no_grad():
            z, gates, scores = self.rmb.features(x.reshape(-1, x.shape[-1]))
        b, t = x.shape[:2]
        z = z.reshape(b, t, -1)
        gates = gates.reshape(b, t, -1)
        scores = scores.reshape(b, t, -1)
        base = torch.cat((self.raw_proj(x), z, gates, scores), dim=-1)
        features = delta_features(base, mask)
        if previous_base is not None:
            features[:, 0, self.base_dim :] = base[:, 0] - previous_base
        features = self.input_ln(features)
        packed = nn.utils.rnn.pack_padded_sequence(
            features, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        packed_out, final_hidden = self.gru(packed, hidden)
        states, _ = nn.utils.rnn.pad_packed_sequence(
            packed_out, batch_first=True, total_length=t
        )
        last_base = base[torch.arange(b, device=x.device), lengths - 1]
        return (
            {
                "g": states,
                "z": z,
                "gates": gates,
                "scores": scores,
                "features": features,
            },
            final_hidden,
            last_base,
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> dict[str, torch.Tensor]:
        encoded, _, _ = self.encode(x, mask)
        states = encoded["g"]
        evidence = self.local_evidence_head(states).squeeze(-1)
        state = self.state_risk_head(states).squeeze(-1)
        lengths = mask.long().sum(1)
        topk = min(self.config.mil_topk, evidence.shape[1])
        mil = evidence.masked_fill(~mask, float("-inf")).topk(topk, dim=1).values
        count = lengths.clamp(max=topk)
        mil = (
            mil.masked_fill(
                torch.arange(topk, device=x.device)[None, :] >= count[:, None], 0
            ).sum(1)
            / count
        )
        trajectory = state.gather(1, (lengths - 1).unsqueeze(1)).squeeze(1)
        return {
            **encoded,
            "evidence_logits": evidence,
            "state_logits": state,
            "evidence_mil_logit": mil,
            "traj_logit": trajectory,
            "traj_score": trajectory.sigmoid(),
        }


class TracesScopeAuditor(TracesCoreAuditor):
    """Causal independent forecast logits for the configured horizons."""

    def __init__(self, rmb: MechanismDiscovery, config: StageBConfig):
        super().__init__(rmb, config)
        self.horizon_heads = nn.ModuleList(
            nn.Linear(config.hidden_size, 1) for _ in config.horizons
        )
        # Core heads have no ScopeJudge supervision and must not be trained by accident.
        for head in (self.local_evidence_head, self.state_risk_head):
            for parameter in head.parameters():
                parameter.requires_grad_(False)

    def logits_from_states(self, states: torch.Tensor) -> torch.Tensor:
        return torch.cat([head(states) for head in self.horizon_heads], dim=-1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> dict[str, torch.Tensor]:
        encoded, _, _ = self.encode(x, mask)
        logits = self.logits_from_states(encoded["g"])
        return {**encoded, "horizon_logits": logits, "horizon_scores": logits.sigmoid()}

    def step(
        self,
        x: torch.Tensor,
        hidden: torch.Tensor | None = None,
        previous_base: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if x.ndim != 2:
            raise ValueError("Incremental input must have shape [batch,input_dim]")
        mask = torch.ones((x.shape[0], 1), dtype=torch.bool, device=x.device)
        encoded, next_hidden, last_base = self.encode(
            x.unsqueeze(1), mask, hidden, previous_base
        )
        return self.logits_from_states(encoded["g"])[:, 0], next_hidden, last_base
