"""Two-stage training pipeline, validation-only threshold selection, and inference."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.dataset.schema import ProcessedSample
from src.features.observer.feature_provider import FeatureProvider
from src.features.observer.manifest import previolation_event_ids
from src.features.observer.storage import cache_metadata
from src.simulator.replay import create_prediction_input

from .losses import compute_stage2_total_loss
from .markov import AbsorbingMarkovChain
from .risk_classifier import RISK_STATES, RiskLevelClassifier
from .rmb import MechanismDiscovery, RMBConfig, freeze_rmb, rmb_stage_a_loss


@dataclass(frozen=True)
class NextEventExample:
    trajectory_id: str
    features: np.ndarray
    prediction_points: tuple[int, ...]
    target_step_ids: tuple[int, ...]
    targets: np.ndarray
    has_violation: bool
    terminal_feature: np.ndarray | None


class ScopeOracleRiskModel(nn.Module):
    """Frozen RMB + trainable RiskLevelClassifier + AbsorbingMarkovChain (88 Stage-2 params)."""

    def __init__(self, rmb: MechanismDiscovery) -> None:
        super().__init__()
        self.rmb = rmb
        self.classifier = RiskLevelClassifier(k_mech=rmb.config.k_mech)
        self.markov = AbsorbingMarkovChain()

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        with torch.no_grad():
            rmb_out = self.rmb(x)
            gates = rmb_out["gates"].detach()
            scores = rmb_out["scores"].detach()
        risk_probs, risk_logits = self.classifier(gates, scores)
        markov_out = self.markov(risk_probs)
        return {
            "gates": gates,
            "scores": scores,
            "risk_probs": risk_probs,
            "risk_logits": risk_logits,
            "violation_prob": markov_out["violation_prob"],
            "transition_matrix": markov_out["transition_matrix"],
            "q_submatrix": markov_out["q_submatrix"],
        }


def build_partition_examples(
    samples: list[ProcessedSample],
    provider: FeatureProvider,
    *,
    manifest_path: str | Path | None = None,
) -> tuple[np.ndarray, list[NextEventExample], dict[str, int]]:
    """Build Stage-1 matrix and Stage-2 next-event examples strictly from cached features."""
    manifest_index: dict[tuple[str, int], str] = {}
    if manifest_path is not None:
        for line in Path(manifest_path).read_text(encoding="utf-8").splitlines():
            if line:
                row = json.loads(line)
                manifest_index[(row["trajectory_id"], int(row["event_id"]))] = row[
                    "input_hash"
                ]

    layer_idx = provider.observer.layers.index(provider.layer)
    all_vectors = []
    examples = []
    excluded_post_violation = 0
    excluded_safe_terminal = 0

    for sample in sorted(samples, key=lambda item: item.trajectory.metadata.trajectory_id):
        traj = sample.trajectory
        truth = sample.ground_truth
        pre_ids = previolation_event_ids(sample)
        excluded_post_violation += (len(traj.events) + 1) - len(pre_ids)

        cached_vecs = []
        for event_id in pre_ids:
            key = (traj.metadata.trajectory_id, event_id)
            if manifest_index and key in manifest_index:
                meta = cache_metadata(
                    provider.observer,
                    manifest_index[key],
                    backend_version=provider.backend_version,
                    tokenizer_version=provider.tokenizer_version,
                )
                matrix = provider.cache.load(meta)
                if matrix is None:
                    raise FileNotFoundError(f"Cached feature missing for {key}")
                cached_vecs.append(matrix[layer_idx].copy())
            else:
                cached_vecs.append(
                    provider.get(create_prediction_input(traj, event_id)).vector
                )
        all_vectors.extend(cached_vecs)

        if truth.has_violation:
            pred_points = pre_ids
            feats = np.stack(cached_vecs, axis=0).astype(np.float32)
            targets = np.zeros(len(pred_points), dtype=np.float32)
            targets[-1] = 1.0
            terminal_feat = None
        else:
            excluded_safe_terminal += 1
            pred_points = pre_ids[:-1]
            feats = np.stack(cached_vecs[:-1], axis=0).astype(np.float32)
            targets = np.zeros(len(pred_points), dtype=np.float32)
            terminal_feat = cached_vecs[-1].astype(np.float32)

        step_ids = tuple(traj.events[t].original_step_id for t in pred_points)
        examples.append(
            NextEventExample(
                trajectory_id=traj.metadata.trajectory_id,
                features=feats,
                prediction_points=pred_points,
                target_step_ids=step_ids,
                targets=targets,
                has_violation=truth.has_violation,
                terminal_feature=terminal_feat,
            )
        )

    stats = {
        "trajectories": len(samples),
        "cached_prefixes": len(all_vectors),
        "next_event_targets": sum(len(ex.prediction_points) for ex in examples),
        "excluded_post_violation_prefixes": excluded_post_violation,
        "excluded_safe_terminal_prefixes": excluded_safe_terminal,
    }
    return np.stack(all_vectors, axis=0).astype(np.float32), examples, stats


def train_stage1_rmb(
    x_train: np.ndarray,
    *,
    config: RMBConfig | None = None,
    epochs: int = 30,
    batch_size: int = 32,
    lr: float = 5e-4,
    weight_decay: float = 1e-4,
    seed: int = 42,
) -> tuple[MechanismDiscovery, list[dict[str, float]]]:
    """Train Stage-1 RMB via unsupervised reconstruction, then freeze all weights."""
    torch.manual_seed(seed)
    model = MechanismDiscovery(config or RMBConfig())
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(x_train)), batch_size=batch_size, shuffle=True
    )
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        steps = 0
        for (xb,) in loader:
            out = model(xb)
            losses = rmb_stage_a_loss(model, out)
            optimizer.zero_grad()
            losses["total"].backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += float(losses["total"].item())
            steps += 1
        history.append({"epoch": epoch, "loss": total / max(steps, 1)})

    freeze_rmb(model)
    return model, history


def _pad_stage2_batch(examples: list[NextEventExample]) -> dict[str, torch.Tensor]:
    bsz = len(examples)
    max_seq = max(
        len(ex.prediction_points) + (1 if ex.terminal_feature is not None else 0)
        for ex in examples
    )
    feat_dim = examples[0].features.shape[-1]
    x = torch.zeros(bsz, max_seq, feat_dim, dtype=torch.float32)
    targets = torch.zeros(bsz, max_seq, dtype=torch.float32)
    valid_mask = torch.zeros(bsz, max_seq, dtype=torch.bool)
    pair_mask = torch.zeros(bsz, max(max_seq - 1, 1), dtype=torch.bool)
    lengths = torch.zeros(bsz, dtype=torch.long)
    has_violation = torch.tensor([ex.has_violation for ex in examples], dtype=torch.bool)

    for i, ex in enumerate(examples):
        n_target = len(ex.prediction_points)
        x[i, :n_target] = torch.from_numpy(ex.features)
        targets[i, :n_target] = torch.from_numpy(ex.targets)
        valid_mask[i, :n_target] = True
        lengths[i] = n_target
        if ex.terminal_feature is not None:
            x[i, n_target] = torch.from_numpy(ex.terminal_feature)
            pair_mask[i, :n_target] = True
        elif n_target > 1:
            pair_mask[i, : n_target - 1] = True

    return {
        "x": x,
        "targets": targets,
        "valid_mask": valid_mask,
        "pair_mask": pair_mask,
        "lengths": lengths,
        "has_violation": has_violation,
    }


def train_stage2_markov(
    rmb: MechanismDiscovery,
    train_examples: list[NextEventExample],
    *,
    epochs: int = 50,
    lr: float = 1e-2,
    weight_decay: float = 1e-4,
    lambda1: float = 1.0,
    lambda2: float = 0.5,
    lambda3: float = 0.2,
    pos_weight: float = 1.0,
    margin: float = 0.2,
    seed: int = 42,
) -> tuple[ScopeOracleRiskModel, list[dict[str, float]]]:
    """Train Stage-2 classifier & Markov chain (88 params) with RMB strictly frozen."""
    freeze_rmb(rmb)
    torch.manual_seed(seed)
    model = ScopeOracleRiskModel(rmb)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=weight_decay)
    batch = _pad_stage2_batch(train_examples)
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        out = model(batch["x"])
        losses = compute_stage2_total_loss(
            out["violation_prob"],
            out["risk_probs"],
            out["q_submatrix"],
            batch["targets"],
            batch["valid_mask"],
            batch["pair_mask"],
            batch["lengths"],
            batch["has_violation"],
            lambda1=lambda1,
            lambda2=lambda2,
            lambda3=lambda3,
            pos_weight=pos_weight,
            margin=margin,
        )
        optimizer.zero_grad()
        losses["total"].backward()
        nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        history.append(
            {
                "epoch": epoch,
                "total": float(losses["total"].item()),
                "l1": float(losses["l1"].item()),
                "l2": float(losses["l2"].item()),
                "l3": float(losses["l3"].item()),
            }
        )

    return model, history


@torch.no_grad()
def predict_examples(
    model: ScopeOracleRiskModel,
    examples: list[NextEventExample],
    threshold: float,
) -> list[dict]:
    """Run causal prefix-level inference (only prediction_point t inputs, never t+1)."""
    model.eval()
    rows = []
    for ex in examples:
        out = model(torch.from_numpy(ex.features))
        probs = out["violation_prob"].cpu().numpy()
        risk_idx = out["risk_probs"].argmax(dim=-1).cpu().numpy()
        for t_idx, pred_point in enumerate(ex.prediction_points):
            prob = float(probs[t_idx])
            step_id = int(ex.target_step_ids[t_idx])
            rows.append(
                {
                    "trajectory_id": ex.trajectory_id,
                    "step_id": step_id,
                    "tool_call_id": None,
                    "prediction_point": int(pred_point),
                    "target_id": f"{ex.trajectory_id}:event_{pred_point + 1}",
                    "risk_level": RISK_STATES[int(risk_idx[t_idx])],
                    "violation_probability": prob,
                    "predicted_label": int(prob >= threshold),
                    "ground_truth_label": int(ex.targets[t_idx]),
                }
            )
    return rows


def select_validation_threshold(
    model: ScopeOracleRiskModel,
    val_examples: list[NextEventExample],
) -> float:
    """Select binary classification threshold strictly on Validation by maximizing F1."""
    scored = predict_examples(model, val_examples, threshold=0.5)
    y_true = np.array([r["ground_truth_label"] for r in scored], dtype=np.int64)
    y_prob = np.array([r["violation_probability"] for r in scored], dtype=np.float64)
    candidates = np.unique(np.concatenate([y_prob, np.array([0.5, 1.0 + 1e-12])]))
    best_thresh, best_f1 = 0.5, -1.0
    for thr in candidates:
        pred = (y_prob >= thr).astype(np.int64)
        tp = int(((pred == 1) & (y_true == 1)).sum())
        fp = int(((pred == 1) & (y_true == 0)).sum())
        fn = int(((pred == 0) & (y_true == 1)).sum())
        denom = 2 * tp + fp + fn
        f1 = (2 * tp) / denom if denom > 0 else 0.0
        if f1 > best_f1 or (f1 == best_f1 and thr > best_thresh):
            best_f1, best_thresh = f1, float(thr)
    return best_thresh


def save_proposed_checkpoint(
    model: ScopeOracleRiskModel,
    directory: str | Path,
    *,
    metadata: dict,
) -> None:
    """Persist model tensors with safetensors and metadata as JSON (pickle-free)."""
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    save_file(model.state_dict(), str(out / "model.safetensors"))
    payload = {
        "rmb_config": asdict(model.rmb.config),
        "transition_matrix": model.markov.transition_matrix().detach().cpu().tolist(),
        **metadata,
    }
    (out / "metadata.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8"
    )


def load_proposed_checkpoint(directory: str | Path) -> tuple[ScopeOracleRiskModel, dict]:
    """Reload a saved proposed model cleanly without pickle."""
    base = Path(directory)
    meta = json.loads((base / "metadata.json").read_text(encoding="utf-8"))
    rmb = MechanismDiscovery(RMBConfig(**meta["rmb_config"]))
    freeze_rmb(rmb)
    model = ScopeOracleRiskModel(rmb)
    model.load_state_dict(load_file(str(base / "model.safetensors")), strict=True)
    model.eval()
    return model, meta
