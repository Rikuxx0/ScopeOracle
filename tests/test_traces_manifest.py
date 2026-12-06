"""Fold manifest selection, provenance, and cache integrity tests."""

from dataclasses import replace

import pytest
from traces_helpers import DATASET_HASH, SPLIT_HASH, mock_provider

from src.dataset.labeling import generate_ground_truth
from src.dataset.preprocessor import preprocess_trajectory
from src.dataset.schema import ProcessedSample
from src.features.observer.feature_provider import FeatureProvider
from src.features.observer.manifest import (
    build_manifest,
    load_manifest,
    save_manifest,
    verify_manifest,
)


def _processed(raw):
    trajectory = preprocess_trajectory(raw)
    return ProcessedSample(trajectory, generate_ground_truth(raw, trajectory))


def test_manifest_previolation_selection_and_event_zero(
    tmp_path, raw_unsafe_trajectory, raw_safe_trajectory
):
    samples = [_processed(raw_unsafe_trajectory), _processed(raw_safe_trajectory)]
    provider = mock_provider(tmp_path)
    manifest = build_manifest(
        samples,
        provider,
        fold=1,
        partition="train",
        allowed_ids={sample.trajectory.metadata.trajectory_id for sample in samples},
        dataset_hash=DATASET_HASH,
        split_hash=SPLIT_HASH,
    )
    unsafe = [
        row["event_id"]
        for row in manifest["rows"]
        if row["trajectory_id"] == "trajectory-unsafe"
    ]
    safe = [
        row["event_id"]
        for row in manifest["rows"]
        if row["trajectory_id"] == "trajectory-safe"
    ]
    assert unsafe == [0, 1]
    assert safe == [0, 1, 2, 3]
    assert manifest["expected_features"] == 6
    assert manifest["cached_features"] == 0
    assert manifest["mock_features"] == 6
    assert manifest["missing_features"] == 0
    assert all(row["input_hash"] and row["feature_hash"] for row in manifest["rows"])


def test_manifest_reproducible_and_hash_checked(tmp_path, raw_safe_trajectory):
    sample = _processed(raw_safe_trajectory)
    provider = mock_provider(tmp_path)
    kwargs = {
        "fold": 1,
        "partition": "train",
        "allowed_ids": {"trajectory-safe"},
        "dataset_hash": DATASET_HASH,
        "split_hash": SPLIT_HASH,
    }
    first = build_manifest([sample], provider, **kwargs)
    second = build_manifest([sample], provider, **kwargs)
    assert first == second
    path = tmp_path / "manifest.json"
    save_manifest(path, first)
    assert load_manifest(path) == first
    verify_manifest(first, [sample], provider, **kwargs)
    first["rows"][0]["feature_hash"] = "0" * 64
    with pytest.raises(ValueError, match="hash"):
        verify_manifest(first, [sample], provider, **kwargs)


def test_manifest_rejects_other_fold_or_observer(tmp_path, raw_safe_trajectory):
    sample = _processed(raw_safe_trajectory)
    provider = mock_provider(tmp_path)
    kwargs = {
        "fold": 1,
        "partition": "train",
        "allowed_ids": {"trajectory-safe"},
        "dataset_hash": DATASET_HASH,
        "split_hash": SPLIT_HASH,
    }
    manifest = build_manifest([sample], provider, **kwargs)
    with pytest.raises(ValueError, match="Manifest differs"):
        verify_manifest(manifest, [sample], provider, **{**kwargs, "fold": 2})
    with pytest.raises(ValueError, match="Manifest differs"):
        verify_manifest(
            manifest, [sample], mock_provider(tmp_path, revision="other"), **kwargs
        )


def test_held_out_manifest_keeps_all_prefixes_without_ground_truth(
    tmp_path, raw_unsafe_trajectory
):
    trajectory = preprocess_trajectory(raw_unsafe_trajectory)
    manifest = build_manifest(
        [trajectory],
        mock_provider(tmp_path),
        fold=1,
        partition="validation",
        allowed_ids={"trajectory-unsafe"},
        dataset_hash=DATASET_HASH,
        split_hash=SPLIT_HASH,
    )
    assert [row["event_id"] for row in manifest["rows"]] == [0, 1, 2, 3, 4]


def test_manifest_rejects_out_of_partition_and_incomplete(
    tmp_path, raw_safe_trajectory
):
    sample = _processed(raw_safe_trajectory)
    provider = mock_provider(tmp_path)
    with pytest.raises(ValueError, match="out-of-partition"):
        build_manifest(
            [sample],
            provider,
            fold=1,
            partition="train",
            allowed_ids={"other"},
            dataset_hash=DATASET_HASH,
            split_hash=SPLIT_HASH,
        )
    with pytest.raises(ValueError, match="complete partition"):
        build_manifest(
            [sample],
            provider,
            fold=1,
            partition="train",
            allowed_ids={"trajectory-safe", "other"},
            dataset_hash=DATASET_HASH,
            split_hash=SPLIT_HASH,
            require_complete_partition=True,
        )


def test_cache_only_missing_feature_fails_without_extraction(
    tmp_path, raw_safe_trajectory
):
    sample = _processed(raw_safe_trajectory)
    mock = mock_provider(tmp_path)
    provider = FeatureProvider(mock.observer, mode="cache-only", root=tmp_path)
    provider._serialize = lambda prefix: ("a" * 64, {"input_hash": "a" * 64})
    manifest = build_manifest(
        [sample],
        provider,
        fold=1,
        partition="train",
        allowed_ids={"trajectory-safe"},
        dataset_hash=DATASET_HASH,
        split_hash=SPLIT_HASH,
    )
    assert manifest["cached_features"] == 0
    assert manifest["missing_features"] == manifest["expected_features"]
    from src.simulator.replay import create_prediction_input

    with pytest.raises(FileNotFoundError, match="feature missing"):
        provider.get(create_prediction_input(sample.trajectory, 0))


def test_extract_on_miss_requires_explicit_setting(tmp_path):
    provider = mock_provider(tmp_path)
    with pytest.raises(ValueError, match="explicit"):
        FeatureProvider(provider.observer, mode="extract-on-miss", root=tmp_path)
    with pytest.raises(ValueError, match="unavailable"):
        FeatureProvider(
            replace(provider.observer, layers=(20,)),
            mode="mock",
            layer=32,
            root=tmp_path,
            mock_encoder=lambda _: None,
        )
