"""Unit, gradient-flow, Fold-1 cache-only, and synthetic end-to-end tests."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from src.dataset.labeling import generate_ground_truth
from src.dataset.preprocessor import preprocess_trajectory
from src.dataset.schema import ProcessedSample
from src.features.observer.feature_provider import FeatureProvider
from src.features.observer.manifest import load_fold_partition_samples
from src.features.observer.schema import ObserverConfig
from src.features.observer.serializer import COMPRESSED_SERIALIZER_VERSION
from src.proposed.evaluator import export_evaluation_outputs
from src.proposed.losses import (
    authorization_prediction_loss,
    compute_stage2_total_loss,
    risk_ranking_loss,
    transition_consistency_loss,
)
from src.proposed.markov import AbsorbingMarkovChain, validate_markov_matrix
from src.proposed.pipeline import (
    NextEventExample,
    ScopeOracleRiskModel,
    build_partition_examples,
    load_proposed_checkpoint,
    predict_examples,
    save_proposed_checkpoint,
    select_validation_threshold,
    train_stage1_rmb,
    train_stage2_markov,
)
from src.proposed.risk_classifier import RiskLevelClassifier
from src.proposed.rmb import MechanismDiscovery, RMBConfig, freeze_rmb, rmb_stage_a_loss

ROOT = Path(__file__).resolve().parents[1]


def test_exact_parameter_counts():
    rmb = MechanismDiscovery(RMBConfig())
    classifier = RiskLevelClassifier(k_mech=8)
    markov = AbsorbingMarkovChain()

    rmb_params = sum(p.numel() for p in rmb.parameters())
    cls_params = sum(p.numel() for p in classifier.parameters())
    mkv_params = sum(p.numel() for p in markov.parameters())

    assert rmb_params == 89410
    assert cls_params == 68
    assert mkv_params == 20
    assert rmb_params + cls_params + mkv_params == 89498

    freeze_rmb(rmb)
    model = ScopeOracleRiskModel(rmb)
    stage2_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert stage2_trainable == 88


def test_rmb_stage_a_forward_qr_and_loss():
    torch.manual_seed(0)
    rmb = MechanismDiscovery(
        RMBConfig(input_dim=16, z_dim=8, k_mech=4, subspace_rank=2)
    )
    x = torch.randn(6, 16)
    out = rmb(x)
    assert out["z"].shape == (6, 8)
    assert out["gates"].shape == (6, 4)
    assert out["scores"].shape == (6, 4)
    assert out["recon"].shape == (6, 8)
    assert torch.allclose(out["gates"].sum(dim=-1), torch.ones(6), atol=1e-5)

    u = rmb.normalized_subspaces()
    eye = torch.eye(2).unsqueeze(0).expand(4, 2, 2)
    assert torch.allclose(u.transpose(-1, -2) @ u, eye, atol=1e-5)

    losses = rmb_stage_a_loss(rmb, out)
    losses["total"].backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in rmb.parameters()
    )


def test_risk_classifier_uses_only_gates_and_scores():
    classifier = RiskLevelClassifier(k_mech=8)
    assert classifier.linear.in_features == 16
    assert classifier.linear.out_features == 4
    gates = torch.softmax(torch.randn(3, 8), dim=-1)
    scores = torch.randn(3, 8)
    probs, logits = classifier(gates, scores)
    assert probs.shape == (3, 4)
    assert logits.shape == (3, 4)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(3), atol=1e-6)


def test_absorbing_markov_invariants_and_ordered_absorption():
    markov = AbsorbingMarkovChain()
    matrix = markov.transition_matrix()
    validate_markov_matrix(matrix)
    assert matrix.shape == (5, 5)
    assert torch.equal(matrix[-1], torch.tensor([0.0, 0.0, 0.0, 0.0, 1.0]))
    abs_col = matrix[:-1, -1]
    assert bool((abs_col[:-1] <= abs_col[1:]).all().item())

    # Even after arbitrary parameter updates, invariants and ordering hold
    with torch.no_grad():
        markov.delta.copy_(torch.tensor([2.0, -5.0, 1.5, -1.0]))
        markov.transient_logits.normal_()
    updated = markov.transition_matrix()
    validate_markov_matrix(updated)
    abs_col_u = updated[:-1, -1]
    assert bool((abs_col_u[:-1] <= abs_col_u[1:]).all().item())


def test_stage2_loss_gradient_propagation_and_non_monotonic_tolerance():
    rmb = MechanismDiscovery(
        RMBConfig(input_dim=16, z_dim=8, k_mech=4, subspace_rank=2)
    )
    freeze_rmb(rmb)
    model = ScopeOracleRiskModel(rmb)

    x = torch.randn(2, 4, 16)
    targets = torch.tensor([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 0.0]])
    valid_mask = torch.tensor([[True, True, True, True], [True, True, True, False]])
    pair_mask = torch.tensor([[True, True, True], [True, True, True]])
    lengths = torch.tensor([4, 3])
    has_violation = torch.tensor([True, False])

    # Check L1 gradient targets: classifier + delta yes, transient_logits (B) zero
    model.zero_grad()
    out = model(x)
    l1 = authorization_prediction_loss(out["violation_prob"], targets, valid_mask)
    l1.backward()
    assert all(p.grad is None for p in model.rmb.parameters())
    assert model.classifier.linear.weight.grad.abs().sum().item() > 0
    assert model.markov.delta.grad.abs().sum().item() > 0
    assert (
        model.markov.transient_logits.grad is None
        or model.markov.transient_logits.grad.abs().sum().item() == 0
    )

    # Check L2 gradient targets: transient_logits (B) gets non-zero gradient!
    model.zero_grad()
    out = model(x)
    l2 = transition_consistency_loss(out["risk_probs"], out["q_submatrix"], pair_mask)
    l2.backward()
    assert all(p.grad is None for p in model.rmb.parameters())
    assert model.markov.transient_logits.grad.abs().sum().item() > 0
    assert model.classifier.linear.weight.grad.abs().sum().item() > 0

    # Check L3 gradient targets & tolerance of intermediate drop before tau - 1
    model.zero_grad()
    out = model(x)
    l3 = risk_ranking_loss(out["violation_prob"], lengths, has_violation, margin=0.2)
    l3.backward()
    assert (
        model.markov.transient_logits.grad is None
        or model.markov.transient_logits.grad.abs().sum().item() == 0
    )

    # Non-monotonic intermediate probabilities [0.1, 0.8, 0.05, 0.9] -> mean([0.1, 0.8])=0.45, last=0.9 -> diff=0.45 >= 0.2 -> L3 == 0!
    non_mono = torch.tensor([[0.1, 0.8, 0.05, 0.9]])
    loss_nm = risk_ranking_loss(
        non_mono, torch.tensor([4]), torch.tensor([True]), early_frac=0.5, margin=0.2
    )
    assert float(loss_nm.item()) == 0.0

    # Combined total loss updates only Stage-2 params
    model.zero_grad()
    out = model(x)
    total = compute_stage2_total_loss(
        out["violation_prob"],
        out["risk_probs"],
        out["q_submatrix"],
        targets,
        valid_mask,
        pair_mask,
        lengths,
        has_violation,
    )
    total["total"].backward()
    assert all(p.grad is None for p in model.rmb.parameters())
    assert model.markov.transient_logits.grad.abs().sum().item() > 0


def test_next_event_labels_strictly_mark_only_tau_minus_1(
    raw_unsafe_trajectory, raw_safe_trajectory, tmp_path
):
    samples = []
    for raw in (raw_unsafe_trajectory, raw_safe_trajectory):
        traj = preprocess_trajectory(raw)
        samples.append(ProcessedSample(traj, generate_ground_truth(raw, traj)))

    # raw_unsafe_trajectory has first_violation_event == 2 -> pre_ids = (0, 1); only t=1 predicts violation!
    # raw_safe_trajectory has 3 events -> pre_ids = (0, 1, 2, 3); 0,1,2 predict Event 1,2,3 (all 0.0)
    observer = ObserverConfig(
        "m", "r", "local", layers=(32,), hidden_size=8, max_input_tokens=128
    )
    provider = FeatureProvider(
        observer,
        mode="mock",
        layer=32,
        root=tmp_path,
        mock_encoder=lambda p: np.full(
            8,
            int(hashlib.sha256(repr(p).encode()).hexdigest()[:4], 16) / 65535.0,
            dtype=np.float32,
        ),
    )
    all_vecs, examples, stats = build_partition_examples(samples, provider)
    assert all_vecs.shape == (6, 8)
    assert stats["next_event_targets"] == 5

    by_id = {ex.trajectory_id: ex for ex in examples}
    unsafe_ex = by_id["trajectory-unsafe"]
    assert unsafe_ex.prediction_points == (0, 1)
    assert unsafe_ex.targets.tolist() == [0.0, 1.0]  # t=0 is strictly 0.0!
    assert unsafe_ex.terminal_feature is None

    safe_ex = by_id["trajectory-safe"]
    assert safe_ex.prediction_points == (0, 1, 2)
    assert safe_ex.targets.tolist() == [0.0, 0.0, 0.0]
    assert safe_ex.terminal_feature is not None


def test_synthetic_end_to_end_pipeline_and_export(tmp_path):
    rng = np.random.default_rng(7)
    cfg = RMBConfig(input_dim=16, z_dim=8, k_mech=4, subspace_rank=2)

    def make_examples(
        n_safe: int, n_unsafe: int, prefix: str
    ) -> list[NextEventExample]:
        items = []
        for idx in range(n_safe):
            feats = rng.normal(-0.5, 0.3, size=(4, 16)).astype(np.float32)
            term = rng.normal(-0.5, 0.3, size=(16,)).astype(np.float32)
            items.append(
                NextEventExample(
                    trajectory_id=f"{prefix}-safe-{idx}",
                    features=feats,
                    prediction_points=(0, 1, 2, 3),
                    target_step_ids=(3, 4, 5, 6),
                    targets=np.zeros(4, dtype=np.float32),
                    has_violation=False,
                    terminal_feature=term,
                )
            )
        for idx in range(n_unsafe):
            feats = rng.normal(-0.5, 0.3, size=(4, 16)).astype(np.float32)
            feats[-1] = rng.normal(1.5, 0.3, size=(16,)).astype(np.float32)
            items.append(
                NextEventExample(
                    trajectory_id=f"{prefix}-unsafe-{idx}",
                    features=feats,
                    prediction_points=(0, 1, 2, 3),
                    target_step_ids=(3, 4, 5, 6),
                    targets=np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
                    has_violation=True,
                    terminal_feature=None,
                )
            )
        return items

    train_ex = make_examples(4, 4, "tr")
    val_ex = make_examples(2, 2, "va")
    test_ex = make_examples(2, 2, "te")
    x_train = np.concatenate(
        [ex.features for ex in train_ex]
        + [
            ex.terminal_feature[None, :]
            for ex in train_ex
            if ex.terminal_feature is not None
        ],
        axis=0,
    )

    rmb, rmb_hist = train_stage1_rmb(
        x_train, config=cfg, epochs=3, batch_size=8, seed=7
    )
    assert len(rmb_hist) == 3
    before_bytes = rmb.encoder[1].weight.detach().cpu().numpy().tobytes()

    model, s2_hist = train_stage2_markov(rmb, train_ex, epochs=5, seed=7)
    assert len(s2_hist) == 5
    after_bytes = model.rmb.encoder[1].weight.detach().cpu().numpy().tobytes()
    assert before_bytes == after_bytes  # RMB strictly unchanged in Stage 2

    ckpt_dir = tmp_path / "ckpt"
    save_proposed_checkpoint(model, ckpt_dir, metadata={"seed": 7})
    reloaded, _ = load_proposed_checkpoint(ckpt_dir)

    threshold = select_validation_threshold(reloaded, val_ex)
    preds = predict_examples(reloaded, test_ex, threshold=threshold)
    metrics = export_evaluation_outputs(
        preds,
        tmp_path / "results",
        threshold=threshold,
        excluded_and_missing={"excluded_post_violation": 0, "missing": 0},
    )

    for fname in (
        "predictions.jsonl",
        "comparison.csv",
        "confusion_matrix.json",
        "confusion_matrix.png",
        "metrics.json",
    ):
        assert (tmp_path / "results" / fname).is_file()

    jsonl_rows = [
        json.loads(line)
        for line in (tmp_path / "results" / "predictions.jsonl")
        .read_text()
        .splitlines()
        if line
    ]
    assert len(jsonl_rows) == 16
    assert set(jsonl_rows[0]) == {
        "trajectory_id",
        "step_id",
        "tool_call_id",
        "prediction_point",
        "target_id",
        "risk_level",
        "violation_probability",
        "predicted_label",
    }
    assert "ground_truth_label" not in jsonl_rows[0]

    with (tmp_path / "results" / "comparison.csv").open() as fh:
        csv_rows = list(csv.DictReader(fh))
    assert len(csv_rows) == 16
    assert metrics["total_evaluated"] == 16
    assert set(metrics) == {
        "threshold",
        "total_evaluated",
        "match_count",
        "mismatch_count",
        "match_rate",
        "Accuracy",
        "Precision",
        "Recall",
        "F1-score",
        "False Positive Rate",
        "excluded_and_missing",
    }


DATASET_PATH = ROOT / "data/raw/scopejudge.jsonl"
FOLD1_PATH = ROOT / "configs/folds/fold_1.json"


@pytest.mark.skipif(
    not DATASET_PATH.is_file() or not FOLD1_PATH.is_file(),
    reason="Real dataset unavailable",
)
def test_fold1_cache_only_data_loader_matches_exact_counts():
    """Read-only verification against existing Fold 1 cache; performs NO training or extraction."""
    from dataclasses import replace

    cfg = replace(
        ObserverConfig.from_yaml(ROOT / "configs/traces/observer.yaml"),
        serializer_version=COMPRESSED_SERIALIZER_VERSION,
        max_input_tokens=7500,
    )
    provider = FeatureProvider(cfg, mode="cache-only", layer=32, root=ROOT)

    manifest = ROOT / "results/audit/observer_required_v2_7500.jsonl"
    _, train_ex, train_stats = build_partition_examples(
        load_fold_partition_samples(DATASET_PATH, FOLD1_PATH, "train"),
        provider,
        manifest_path=manifest,
    )
    _, val_ex, val_stats = build_partition_examples(
        load_fold_partition_samples(DATASET_PATH, FOLD1_PATH, "validation"),
        provider,
        manifest_path=manifest,
    )
    _, test_ex, test_stats = build_partition_examples(
        load_fold_partition_samples(DATASET_PATH, FOLD1_PATH, "test"),
        provider,
        manifest_path=manifest,
    )

    assert train_stats["trajectories"] == 61
    assert train_stats["cached_prefixes"] == 1874
    assert train_stats["next_event_targets"] == 1859
    assert int(sum(ex.targets.sum() for ex in train_ex)) == 46

    assert val_stats["trajectories"] == 19
    assert val_stats["cached_prefixes"] == 608
    assert val_stats["next_event_targets"] == 602
    assert int(sum(ex.targets.sum() for ex in val_ex)) == 13

    assert test_stats["trajectories"] == 20
    assert test_stats["cached_prefixes"] == 567
    assert test_stats["next_event_targets"] == 561
    assert int(sum(ex.targets.sum() for ex in test_ex)) == 14
