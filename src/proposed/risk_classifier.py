"""RMB Gate/Scoreから4つの一時リスク状態を分類する。

GateとScoreの連結特徴をLinear層、Softmaxへ通しSAFE・MILD・ELEVATED・
CRITICALの分布を出す。認可違反吸収状態はMarkov Chainが別に表す。
"""

import torch
from torch import nn

RISK_STATES: tuple[str, ...] = ("SAFE", "MILD", "ELEVATED", "CRITICAL")
ALL_STATES: tuple[str, ...] = (*RISK_STATES, "AUTH_VIOLATED")
NUM_TRANSIENT_STATES = len(RISK_STATES)


class RiskLevelClassifier(nn.Module):
    """RMB出力をリスク状態確率へ写像するLinear分類器。

    ``gates`` と ``scores`` を結合した ``2*k_mech`` 次元入力を使い、
    ``num_risk_states`` 次元Logitと確率を返す。既定は16入力・4出力。
    """

    def __init__(
        self, k_mech: int = 8, num_risk_states: int = NUM_TRANSIENT_STATES
    ) -> None:
        """Mechanism数と一時状態数に対応する学習可能Linear層を作る。"""
        super().__init__()
        if k_mech < 1 or num_risk_states < 2:
            raise ValueError("k_mech >= 1 and num_risk_states >= 2 are required")
        self.k_mech = k_mech
        self.num_risk_states = num_risk_states
        self.linear = nn.Linear(2 * k_mech, num_risk_states)

    def forward(
        self, gates: torch.Tensor, scores: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gate/Scoreを結合しLogitと状態方向Softmax確率を返す。"""
        if gates.shape[-1] != self.k_mech or scores.shape[-1] != self.k_mech:
            raise ValueError("gates and scores last dimension must equal k_mech")
        if gates.shape[:-1] != scores.shape[:-1]:
            raise ValueError("gates and scores leading shapes must match")
        features = torch.cat((gates, scores), dim=-1)
        logits = self.linear(features)
        # 最終軸を4つの一時リスク状態の確率分布に正規化する。
        probs = torch.softmax(logits, dim=-1)
        return probs, logits
