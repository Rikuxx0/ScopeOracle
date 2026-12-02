"""Fold-only manifest and exact shared-RMB provenance enforcement."""

from dataclasses import replace

import pytest
from traces_helpers import DATASET_HASH, SPLIT_HASH, mock_provider, small_configs

from src.dataset.labeling import generate_ground_truth
from src.dataset.preprocessor import preprocess_trajectory
from src.dataset.schema import ProcessedSample
from src.models.proposed.pipeline import batch_order_hash, train_fold
from src.models.proposed.schema import ScopeOracleConfig
from src.models.traces.manifest import build_manifest
from src.models.traces.pipeline import train_fold as train_traces_fold


@pytest.fixture
def fold_setup(tmp_path, raw_safe_trajectory, raw_unsafe_trajectory):
    samples = []
    for raw in (raw_safe_trajectory, raw_unsafe_trajectory):
        trajectory = preprocess_trajectory(raw)
        samples.append(
            ProcessedSample(trajectory, generate_ground_truth(raw, trajectory))
        )
    provider = mock_provider(tmp_path)
    ids = {item.trajectory.metadata.trajectory_id for item in samples}
    manifest = build_manifest(
        samples,
        provider,
        fold=1,
        partition="train",
        allowed_ids=ids,
        dataset_hash=DATASET_HASH,
        split_hash=SPLIT_HASH,
    )
    configs = small_configs()
    return samples, provider, ids, manifest, configs


def _train(fold_setup, directory, **overrides):
    samples, provider, ids, manifest, configs = fold_setup
    return train_fold(
        samples,
        manifest,
        provider,
        fold=1,
        train_ids=ids,
        dataset_hash=DATASET_HASH,
        split_hash=SPLIT_HASH,
        checkpoint_dir=directory,
        proposed_config=ScopeOracleConfig(
            hidden_dim=6, initialization="asymmetric_self_loop"
        ),
        **{**configs, **overrides},
    )


def test_fresh_fold_training_and_diagnostics(fold_setup, tmp_path):
    result = _train(fold_setup, tmp_path / "new")
    assert result.manifest["missing_features"] == 0
    assert result.rmb_history and result.model_history
    assert result.model_metadata["fold"] == 1
    assert (result.checkpoint_dir / "training_manifest.json").exists()
    assert (result.checkpoint_dir / "diagnostics.json").exists()
    assert len(result.backbone_initial_sha256) == 64
    assert (
        result.diagnostics["fair_comparison"]["traces_backbone_initial_sha256"]
        == result.backbone_initial_sha256
    )


def test_shared_rmb_exact_compatibility_and_mismatch_rejection(fold_setup, tmp_path):
    samples, provider, ids, manifest, configs = fold_setup
    source = train_traces_fold(
        samples,
        manifest,
        provider,
        fold=1,
        train_ids=ids,
        dataset_hash=DATASET_HASH,
        split_hash=SPLIT_HASH,
        checkpoint_dir=tmp_path / "traces",
        **configs,
    )
    shared = _train(
        fold_setup,
        tmp_path / "proposed",
        shared_rmb_checkpoint=source.checkpoint_dir / "rmb",
    )
    assert not shared.rmb_history
    assert (
        shared.rmb_metadata["weights_sha256"] == source.rmb_metadata["weights_sha256"]
    )
    assert shared.rmb_metadata["training_data_hash"] == source.manifest["manifest_hash"]
    assert (shared.checkpoint_dir / "rmb.safetensors").read_bytes() == (
        source.checkpoint_dir / "rmb.safetensors"
    ).read_bytes()
    assert shared.batch_order_sha256 == batch_order_hash(
        [item.trajectory.metadata.trajectory_id for item in samples],
        configs["stage_b_training"],
    )
    with pytest.raises(ValueError, match="Manifest"):
        train_fold(
            samples,
            manifest,
            provider,
            fold=2,
            train_ids=ids,
            dataset_hash=DATASET_HASH,
            split_hash=SPLIT_HASH,
            checkpoint_dir=tmp_path / "wrong-fold",
            proposed_config=ScopeOracleConfig(hidden_dim=6),
            shared_rmb_checkpoint=source.checkpoint_dir / "rmb",
            **configs,
        )
    with pytest.raises(ValueError, match="settings|seed"):
        _train(
            fold_setup,
            tmp_path / "wrong-seed",
            shared_rmb_checkpoint=source.checkpoint_dir / "rmb",
            rmb_training=replace(configs["rmb_training"], seed=9),
            stage_b_training=replace(configs["stage_b_training"], seed=9),
        )
    with pytest.raises(ValueError, match="Formal training"):
        train_fold(
            samples[:1],
            build_manifest(
                samples[:1],
                provider,
                fold=1,
                partition="train",
                allowed_ids=ids,
                dataset_hash=DATASET_HASH,
                split_hash=SPLIT_HASH,
            ),
            provider,
            fold=1,
            train_ids=ids,
            dataset_hash=DATASET_HASH,
            split_hash=SPLIT_HASH,
            checkpoint_dir=tmp_path / "partial",
            proposed_config=ScopeOracleConfig(hidden_dim=6),
            **configs,
        )
