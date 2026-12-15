"""TRACES Stage-Aを参考にしたScopeOracle表現メカニズムバンク（RMB）。

Observer入力を潜在表現へ写像し、MechanismごとのCenter/Subspaceとの適合度、
Gate、再構成表現を計算する。Stage 1損失と固定処理を提供する。
"""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class RMBConfig:
    """RMBの入力幅、潜在次元、Mechanism数、Subspace Rank等の設定。

    現行既定値はScopeJudge用の構成であり、Stage 1の学習可能パラメータ数は
    89,410。値はCheckpoint互換性に関わるため固定構成として扱う。
    """

    input_dim: int = 2560
    z_dim: int = 32
    k_mech: int = 8
    subspace_rank: int = 4
    dropout: float = 0.1
    eps: float = 1e-8

    def __post_init__(self) -> None:
        """次元・Rank・Dropoutの範囲を検証する。"""
        if (
            self.input_dim < 1
            or self.z_dim < 1
            or self.k_mech < 1
            or self.subspace_rank < 1
        ):
            raise ValueError("RMB dimensions must be positive")
        if self.subspace_rank > self.z_dim:
            raise ValueError("subspace_rank cannot exceed z_dim")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must lie in [0, 1)")


class MechanismDiscovery(nn.Module):
    """EncoderとCenter/直交SubspaceからMechanism表現を学習するRMB。

    学習対象はEncoder、Center、Subspace、Score係数。入力末尾次元は
    ``input_dim``、潜在出力は ``z_dim``、Mechanism出力は ``k_mech``。
    """

    def __init__(self, config: RMBConfig | None = None) -> None:
        """設定に基づきEncoderと学習可能Mechanism Bankを初期化する。"""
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
        self.centers = nn.Parameter(torch.randn(config.k_mech, config.z_dim) * 0.02)
        self.subspaces = nn.Parameter(
            torch.randn(config.k_mech, config.z_dim, config.subspace_rank) * 0.02
        )
        self.log_alpha = nn.Parameter(torch.tensor(0.0))
        self.log_beta = nn.Parameter(torch.tensor(0.0))

    def normalized_subspaces(self) -> torch.Tensor:
        """各Subspace基底へQR分解を適用し直交化テンソルを返す。

        Returns:
            Shape ``[k_mech, z_dim, subspace_rank]`` の直交基底。
        """
        # QRは学習パラメータを直交部分空間の基底として用いるために適用する。
        return torch.stack(
            [
                torch.linalg.qr(self.subspaces[k], mode="reduced")[0]
                for k in range(self.config.k_mech)
            ],
            dim=0,
        )

    def match(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """潜在表現と各MechanismのCenter/Subspace適合度を計算する。

        Args:
            z: Shape ``[batch, z_dim]`` のEncoder出力。

        Returns:
            Softmax Gate ``[batch, k_mech]``、Score、直交Subspace基底。
        """
        u = self.normalized_subspaces()
        z_norm = F.normalize(z, dim=-1)
        c_norm = F.normalize(self.centers, dim=-1)
        # 正規化内積はEncoder表現とCenter間のCosine Similarityに対応する。
        center_score = z_norm @ c_norm.t()

        # Centerからの残差を各直交Subspaceへ射影し、その係数NormをScoreにする。
        residual = z.unsqueeze(1) - self.centers.unsqueeze(0)
        proj = torch.einsum("bkz,kzr->bkr", residual, u)
        subspace_score = torch.norm(proj, dim=-1)

        scores = (
            F.softplus(self.log_alpha) * center_score
            + F.softplus(self.log_beta) * subspace_score
        )
        # Mechanism方向に正規化し、各入力に対する混合重みを得る。
        gates = F.softmax(scores, dim=-1)
        return gates, scores, u

    def reconstruct(
        self, z: torch.Tensor, gates: torch.Tensor, u: torch.Tensor
    ) -> torch.Tensor:
        """Centerと部分空間射影をGate加重し潜在表現を再構成する。"""
        residual = z.unsqueeze(1) - self.centers.unsqueeze(0)
        # 残差を各Subspaceへ射影してから元の潜在空間へ戻す。
        coeff = torch.einsum("bkz,kzr->bkr", residual, u)
        recon_each = self.centers.unsqueeze(0) + torch.einsum("bkr,kzr->bkz", coeff, u)
        return (gates.unsqueeze(-1) * recon_each).sum(dim=1)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """入力末尾次元を検証し、潜在表現・Gate・Score・再構成を返す。

        Args:
            x: 任意の先行Shapeと ``input_dim`` を持つ有限Tensor。

        Returns:
            入力先行Shapeを維持した各潜在出力の辞書。
        """
        if x.shape[-1] != self.config.input_dim:
            raise ValueError("Input feature dimension mismatch")
        if not torch.isfinite(x).all():
            raise ValueError("Input features must be finite")
        lead_shape = x.shape[:-1]
        # 線形層へ渡すため先行次元を一時的にまとめ、出力時に元のShapeを戻す。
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
        """CenterのGram直交性と異なるSubspace間の重なり損失を計算する。"""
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
                sub_loss = sub_loss + (cross**2).mean()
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
    """Stage 1の再構成、Gateエントロピー、Bank多様性・利用損失を返す。

    Args:
        model: 損失設定と多様性損失を持つRMB。
        out: ``forward`` が返す潜在表現、Gate、再構成値。

    Returns:
        各損失成分と重み付き合計を持つ辞書。
    """
    eps = model.config.eps
    gates = out["gates"].reshape(-1, model.config.k_mech)
    z = out["z"].reshape(-1, model.config.z_dim)
    recon = out["recon"].reshape(-1, model.config.z_dim)

    loss_recon = F.mse_loss(recon, z)
    # GateのShannon Entropyを小さくし、Mechanism割当の集中を促す項。
    loss_sparse = -(gates * torch.log(gates + eps)).sum(dim=-1).mean()
    loss_diverse = model.diversity_loss()
    usage = gates.mean(dim=0)
    # 利用率が小さいMechanismへ対数罰則を与える既存Coverage項。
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
    """RMBを評価モードにし、Stage 2から全パラメータを固定する。"""
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
