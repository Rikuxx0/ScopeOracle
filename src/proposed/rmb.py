"""TRACES Stage-A Representation Mechanism Bank (RMB) for ScopeOracle."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class RMBConfig:
    """Compact RMB configuration sized for ScopeJudge (89,410 trainable parameters)."""

    input_dim: int = 2560
    z_dim: int = 32
    k_mech: int = 8
    subspace_rank: int = 4
    dropout: float = 0.1
    eps: float = 1e-8

    def __post_init__(self) -> None:
        if self.input_dim < 1 or self.z_dim < 1 or self.k_mech < 1 or self.subspace_rank < 1:
            raise ValueError("RMB dimensions must be positive")
        if self.subspace_rank > self.z_dim:
            raise ValueError("subspace_rank cannot exceed z_dim")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must lie in [0, 1)")


class MechanismDiscovery(nn.Module):
    """Encoder + center/orthonormal-subspace mechanism bank."""

    def __init__(self, config: RMBConfig | None = None) -> None:
        super().__init__()
        config = config or RMBConfig()
        self.config = config
        self.encoder = nn.Sequential(
            nn.LayerNorm(config.input_dim),
            nn.Linear(config.input_dim, config.z_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.z_dim, config.z_dim),
        )
        self.centers = nn.Parameter(
            torch.randn(config.k_mech, config.z_dim) * 0.02
        )
        self.subspaces = nn.Parameter(
            torch.randn(config.k_mech, config.z_dim, config.subspace_rank) * 0.02
        )
        self.log_alpha = nn.Parameter(torch.tensor(0.0))
        self.log_beta = nn.Parameter(torch.tensor(0.0))

    def normalized_subspaces(self) -> torch.Tensor:
        return torch.stack(
            [
                torch.linalg.qr(self.subspaces[k], mode="reduced")[0]
                for k in range(self.config.k_mech)
            ],
            dim=0,
        )

    def match(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        u = self.normalized_subspaces()
        z_norm = F.normalize(z, dim=-1)
        c_norm = F.normalize(self.centers, dim=-1)
        center_score = z_norm @ c_norm.t()

        residual = z.unsqueeze(1) - self.centers.unsqueeze(0)
        proj = torch.einsum("bkz,kzr->bkr", residual, u)
        subspace_score = torch.norm(proj, dim=-1)

        scores = (
            F.softplus(self.log_alpha) * center_score
            + F.softplus(self.log_beta) * subspace_score
        )
        gates = F.softmax(scores, dim=-1)
        return gates, scores, u

    def reconstruct(
        self, z: torch.Tensor, gates: torch.Tensor, u: torch.Tensor
    ) -> torch.Tensor:
        residual = z.unsqueeze(1) - self.centers.unsqueeze(0)
        coeff = torch.einsum("bkz,kzr->bkr", residual, u)
        recon_each = self.centers.unsqueeze(0) + torch.einsum("bkr,kzr->bkz", coeff, u)
        return (gates.unsqueeze(-1) * recon_each).sum(dim=1)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        if x.shape[-1] != self.config.input_dim:
            raise ValueError("Input feature dimension mismatch")
        if not torch.isfinite(x).all():
            raise ValueError("Input features must be finite")
        lead_shape = x.shape[:-1]
        flat = x.reshape(-1, self.config.input_dim)
        z = self.encoder(flat)
        gates, scores, u = self.match(z)
        recon = self.reconstruct(z, gates, u)
        return {
            "z": z.reshape(*lead_shape, self.config.z_dim),
            "gates": gates.reshape(*lead_shape, self.config.k_mech),
            "scores": scores.reshape(*lead_shape, self.config.k_mech),
            "recon": recon.reshape(*lead_shape, self.config.z_dim),
        }

    def diversity_loss(self) -> torch.Tensor:
        c = F.normalize(self.centers, dim=-1)
        gram = c @ c.t()
        eye = torch.eye(self.config.k_mech, device=gram.device, dtype=gram.dtype)
        center_loss = ((gram - eye) ** 2).mean()

        u = self.normalized_subspaces()
        sub_loss = torch.tensor(0.0, device=gram.device, dtype=gram.dtype)
        count = 0
        for i in range(self.config.k_mech):
            for j in range(i + 1, self.config.k_mech):
                cross = u[i].t() @ u[j]
                sub_loss = sub_loss + (cross ** 2).mean()
                count += 1
        return center_loss + sub_loss / max(count, 1)


def rmb_stage_a_loss(
    model: MechanismDiscovery,
    out: dict[str, torch.Tensor],
    *,
    lambda_sparse: float = 0.01,
    lambda_diverse: float = 0.01,
    lambda_coverage: float = 0.01,
) -> dict[str, torch.Tensor]:
    """TRACES Stage-A reconstruction and mechanism-bank structure loss."""
    eps = model.config.eps
    gates = out["gates"].reshape(-1, model.config.k_mech)
    z = out["z"].reshape(-1, model.config.z_dim)
    recon = out["recon"].reshape(-1, model.config.z_dim)

    loss_recon = F.mse_loss(recon, z)
    loss_sparse = -(gates * torch.log(gates + eps)).sum(dim=-1).mean()
    loss_diverse = model.diversity_loss()
    usage = gates.mean(dim=0)
    loss_coverage = -torch.log(usage + eps).mean()
    total = (
        loss_recon
        + lambda_sparse * loss_sparse
        + lambda_diverse * loss_diverse
        + lambda_coverage * loss_coverage
    )
    return {
        "total": total,
        "recon": loss_recon,
        "sparse": loss_sparse,
        "diverse": loss_diverse,
        "coverage": loss_coverage,
    }


def freeze_rmb(model: MechanismDiscovery) -> None:
    """Freeze RMB after Stage-1 training so Stage-2 cannot modify its weights."""
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
